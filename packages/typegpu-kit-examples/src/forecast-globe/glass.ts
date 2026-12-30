import { cameras, post } from '@typegpu/kit';
import type { targets } from '@typegpu/kit';
import { linearToSrgb } from '@typegpu/color';
import { sdRoundedBox2d } from '@typegpu/sdf';
import { d, std, type TgpuRoot } from 'typegpu';

/** Refraction of the liquid against the air. */
const BEND = 1 / 1.24;

export const Print = d.struct({
  /** The two inks, linear, and the two that spread over them. */
  ink: d.vec3f,
  /** Aspect ratio of the picture. */
  aspect: d.f32,
  paper: d.vec3f,
  /** How far the new inks have spread, in picture heights. */
  spread: d.f32,
  nextInk: d.vec3f,
  /** 1 while lightning swaps ink and paper. */
  flash: d.f32,
  nextPaper: d.vec3f,
  /** Radians a pixel spans. */
  pixel: d.f32,
  centre: d.vec3f,
  /** Where the new inks spread from. */
  source: d.vec2f,
});
type Picture = targets.Target<{ format: 'rgba8unorm'; sampled: true }>;

/**
 * Prints the picture in its two inks and lays the glass over it, the one smooth thing in the
 * frame. The rays bend into the globe and read what is in it where they cross its middle.
 */
export function createGlass(
  root: TgpuRoot,
  options: {
    outside: Picture;
    inside: Picture;
    format: GPUTextureFormat;
    view: cameras.CustomCamera;
    /** The view `inside` is drawn with. */
    close: cameras.CustomCamera;
  },
) {
  const { outside, inside, view, close } = options;
  const print = root.createUniform(Print);
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** A soft window reflected in the glass, for a reflected direction. */
  const windowIn = (direction: d.v3f) => {
    'use gpu';
    const towards = std.normalize(d.vec3f(-0.62, 0.62, 0.62));
    const right = std.normalize(std.cross(d.vec3f(0, 1, 0), towards));
    const up = std.cross(towards, right);
    const ahead = std.dot(direction, towards);
    const p = d.vec2f(std.dot(direction, right), std.dot(direction, up)) / std.max(ahead, 0.05);
    const pane = sdRoundedBox2d(std.abs(p) - d.vec2f(0.2, 0.25), d.vec2f(0.17, 0.22), 0.05);
    const lit = std.smoothstep(0.025, -0.025, pane) * std.smoothstep(-0.65, 0.5, p.y + p.x * 0.3);
    return std.select(d.f32(0), lit, ahead > 0.05);
  };

  const fragment = (uv: d.v2f) => {
    'use gpu';
    const p = Print(print.$);
    const ndc = d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2);
    const base = std.textureSampleLevel(outside.$, linear.$, uv, 0);

    // The new inks run out from where the globe hit the table
    const off = std.length((uv - p.source) * d.vec2f(p.aspect, 1));
    const fresh = std.smoothstep(-0.0015, 0.0015, p.spread - off);
    const dark = std.mix(p.ink, p.nextInk, fresh);
    const light = std.mix(p.paper, p.nextPaper, fresh);
    const ink = std.mix(dark, light, p.flash);
    const paper = std.mix(light, dark, p.flash);
    let color = std.mix(ink, paper, base.x);

    const ray = cameras.rayOf(view.uniform.$, ndc);
    const toCentre = p.centre - ray.origin;
    const middle = std.dot(toCentre, ray.direction);
    const miss = ray.direction * middle - toCentre;
    const out = std.length(miss);
    const pixel = middle * p.pixel;
    const covered = std.saturate((1 - out) / pixel + 0.5) * (1 - base.y);
    if (covered > 0) {
      const half = std.sqrt(std.max(1 - out * out, 0));
      const normal = std.normalize(miss - ray.direction * half);
      const bent = std.refract(ray.direction, normal, BEND);
      const ahead = std.normalize(toCentre);
      const run = -std.dot(normal, ahead) / std.max(std.dot(bent, ahead), 0.05);
      const seen = p.centre + normal + bent * run;
      const clip = close.uniform.$.viewProjection * d.vec4f(seen, 1);
      const at = (clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5;
      const held = std.textureSampleLevel(inside.$, linear.$, at, 0).x;
      let glass = std.mix(ink, paper, held);

      // Smooth light in the thickness of the glass, towards its edge
      const thick = std.smoothstep(0.9, 0.985, out);
      const above = std.saturate(normal.y * 0.5 + 0.5 - normal.x * 0.35);
      const wall = std.mix(std.mix(ink, paper, 0.72), std.mix(paper, d.vec3f(1), 0.6), above);
      glass = std.mix(glass, wall, thick * 0.82);
      const line = std.smoothstep(0.976, 0.992, out);
      glass = std.mix(glass, std.mix(ink, paper, 0.12 * above), line * 0.9);

      const mirrored = std.reflect(ray.direction, normal);
      const shine = windowIn(mirrored) * 0.92;
      // Light gathered at the far side, low on the right
      const low = std.saturate(std.dot(normal, std.normalize(d.vec3f(0.62, -0.5, 0.35))));
      const pool = std.smoothstep(0.86, 1, low) * std.smoothstep(0.98, 0.9, out) * 0.5;
      const sheen = std.pow(std.saturate(1 - out), 0.5) * std.saturate(normal.y + 0.1) * 0.08;
      const lit = std.saturate(shine + pool + sheen);
      glass = std.mix(glass, d.vec3f(1), lit);
      color = std.mix(color, glass, covered);
    }
    return d.vec4f(linearToSrgb(std.saturate(color)), 1);
  };

  const pass = post.create(root, {
    source: outside,
    shared: [outside, inside],
    fragment,
    format: options.format,
    label: 'glass',
  });
  return { print, record: pass.record };
}
